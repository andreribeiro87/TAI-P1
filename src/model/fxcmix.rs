//! FxCmix probability model for arithmetic coding.
//!
//! An extended context-mixing model inspired by the **fx2-cmix** Hutter Prize
//! submission by Kaido Orav and Byron Knoll
//! (<https://github.com/kaitz/fx2-cmix>, improvements incorporated into
//! cmix v21).
//!
//! ## Key improvements over [`CMixModel`](super::cmix::CMixModel)
//!
//! ### 1 — Context-dependent mixer weights
//!
//! The basic CMix model maintains a single global `log_alpha` vector of K
//! exponential weights.  FxCmix keeps **256 independent weight vectors**,
//! one per possible preceding byte (`ctx1`).  This directly mirrors the
//! "mixer contexts more similar to fxcm" change that was the primary mixing
//! improvement in fx2-cmix: different substreams (e.g. ASCII text, binary
//! headers, image data) get their own blend of sub-models.
//!
//! ### 2 — More diverse sub-models (K = 8)
//!
//! In addition to the five order-(0 – 4) tables from CMixModel, FxCmix adds:
//!
//! * **Sparse-2a** — context = (byte[−1], byte[−3]), skipping byte[−2].
//!   Captures local skip-1 repetitions common in UTF-8, structured binary
//!   and escaped text.  Inspired by the fx2-cmix sparse match model.
//! * **Sparse-2b** — context = (byte[−1], byte[−5]), a wider skip.
//! * **Match model** — a 64 K-entry hash table maps a 3-byte context hash to
//!   the most-recently observed following byte.  When a collision-free hit is
//!   found the matched byte receives extra probability mass [`MATCH_BOOST`].
//!   Both encoder and decoder rebuild this table identically (same input,
//!   same update sequence).
//!
//! ### 3 — Weight-update skipping
//!
//! If the mixer already predicts the true symbol with probability
//! `≥ 1 − SKIP_THRESHOLD`, the exponential-weight update is skipped.
//! A perfectly confident, correct prediction does not need to be reinforced.
//! This directly implements the "weight update skipping when error is below
//! threshold" feature from fx2-cmix and provides a small speed-up without
//! hurting compression ratio.
//!
//! ## Architecture diagram
//!
//! ```text
//! ┌──────┐ ┌──────┐ ┌──────┐ ┌──────┐ ┌──────┐ ┌──────┐ ┌──────┐ ┌───────┐
//! │Ord.0 │ │Ord.1 │ │Ord.2 │ │Ord.3 │ │Ord.4 │ │Sp.2a │ │Sp.2b │ │ Match │
//! └──┬───┘ └──┬───┘ └──┬───┘ └──┬───┘ └──┬───┘ └──┬───┘ └──┬───┘ └──┬────┘
//!    │p₀      │p₁      │p₂      │p₃      │p₄      │p₅      │p₆      │p₇
//!    └─────────┴────────┴────────┴────────┴────────┴────────┴────────┘
//!                                      │
//!                        ┌─────────────▼──────────────┐
//!                        │  Context-dependent mixer    │
//!                        │  α = softmax(log_α[ctx1])  │
//!                        │  P(s) = Σ αₖ · pₖ(s)      │
//!                        │  update skipped if sharp   │
//!                        └─────────────┬──────────────┘
//!                                      │
//!                               P(next symbol)
//! ```
//!
//! ## Memory
//!
//! | Component                  | Entries          | RAM (NS = 257)   |
//! |----------------------------|------------------|------------------|
//! | Order-0                    | 1                | ≈ 0.5 KB         |
//! | Order-1                    | 256 (eager)      | ≈ 128 KB         |
//! | Order-2                    | ≤ 65 536 (lazy)  | ≤ 32 MB          |
//! | Order-3                    | ≤ 200 000 (cap)  | ≤ 100 MB         |
//! | Order-4                    | ≤ 150 000 (cap)  | ≤ 75 MB          |
//! | Sparse-2a + 2b             | ≤ 2 × 65 536     | ≤ 64 MB          |
//! | Match table                | 65 536 × 2 B     | = 128 KB         |
//! | Mixer weights              | 256 × 8 × 8 B    | = 16 KB          |
//! | **Total**                  |                  | **≤ ~271 MB**    |
//!
//! ## Credit
//!
//! fx2-cmix by Kaido Orav and Byron Knoll —
//! <https://github.com/kaitz/fx2-cmix> (GPL-3.0).
//!
//! The arithmetic-coding crate by Jordan —
//! <https://crates.io/crates/arithmetic-coding>.

use std::collections::HashMap;
use std::ops::Range;

use arithmetic_coding::Model;

/// Number of sub-models in the mixture.
const K: usize = 8;

/// Learning rate η for the per-context exponential weighting update.
const ETA: f64 = 0.04;

/// Prediction confidence threshold for weight-update skipping.
///
/// If the mixer's weight for the true symbol already makes it contribute
/// more than `1 − SKIP_THRESHOLD` of the total denominator, the mixer
/// weights are left unchanged.  This is the fx2-cmix "update skipping when
/// error is below threshold" optimisation.
const SKIP_THRESHOLD: f64 = 1e-4;

/// Denominator cap shared with all other models in this crate.
pub const MAX_DENOM: u32 = 1 << 14;

/// Maximum order-3 context entries before new ones are silently dropped.
const MAX_O3: usize = 200_000;

/// Maximum order-4 context entries before new ones are silently dropped.
const MAX_O4: usize = 150_000;

/// Number of entries in the match model's hash table.  64 K × 2 B = 128 KB.
const MATCH_TABLE_SIZE: usize = 1 << 16;

/// Extra probability mass given to the byte predicted by the match model.
///
/// The virtual match-model SubEntry has count = 1 for every slot and
/// `count += MATCH_BOOST` for the matched slot, with
/// `total = num_slots + MATCH_BOOST`.
const MATCH_BOOST: u32 = 16;

// ── Per-context frequency entry ───────────────────────────────────────────────

/// Frequency counts and running total for one context slot.
///
/// All slots start at 1 (Laplace prior); the rescaling policy halves all
/// counts (min 1) when `total` reaches [`MAX_DENOM`].
struct SubEntry {
    counts: Vec<u16>,
    total: u32,
}

impl SubEntry {
    fn new_laplace(num_slots: usize) -> Self {
        Self {
            counts: vec![1u16; num_slots],
            total: num_slots as u32,
        }
    }

    #[inline]
    fn observe(&mut self, slot: usize) {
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

// ── FxCmix model ──────────────────────────────────────────────────────────────

/// Extended context-mixing model with context-dependent weights, sparse
/// contexts, a match model, and weight-update skipping.
///
/// Construct with [`FxCmixModel::new_with_active`] for both compression and
/// decompression.  Both sides must receive the same active-byte mask so that
/// their internal states stay identical.
use super::{ALPHABET_SIZE, NUM_SLOTS};

pub struct FxCmixModel {
    num_slots: usize,
    slot_to_byte: Vec<u8>,
    byte_to_slot: [u16; ALPHABET_SIZE],

    // ── Sub-model tables ──────────────────────────────────────────────────────

    /// Order-0: single global entry.
    e0: SubEntry,
    /// Order-1: 256 eager entries, one per preceding byte.
    e1: Box<[SubEntry]>,
    /// Order-2: keyed by last 2 bytes as `u16`, lazily allocated.
    e2: HashMap<u16, SubEntry>,
    /// Order-3: keyed by last 3 bytes in low 24 bits of `u32`, capped.
    e3: HashMap<u32, SubEntry>,
    /// Order-4: keyed by a 32-bit FNV-inspired hash of last 4 bytes, capped.
    e4: HashMap<u32, SubEntry>,
    /// Sparse-2a: context = (byte[−1], byte[−3]) packed as `u16`.
    esp1: HashMap<u16, SubEntry>,
    /// Sparse-2b: context = (byte[−1], byte[−5]) packed as `u16`.
    esp2: HashMap<u16, SubEntry>,

    e3_count: usize,
    e4_count: usize,

    // ── Context registers ─────────────────────────────────────────────────────

    ctx1: u8,
    ctx2: u16,
    ctx3: u32,
    ctx4: u32,

    /// Circular buffer of the 8 most-recently seen bytes.
    ///
    /// `hist[(hist_pos.wrapping_sub(i)) & 7]` gives the byte at position −i
    /// (1-indexed: −1 = most recent).  `hist_pos` advances by 1 after each
    /// `update` call.
    hist: [u8; 8],
    hist_pos: usize,

    /// Number of symbols seen so far, saturated at 8.
    seen: usize,

    // ── Match model ───────────────────────────────────────────────────────────

    /// `match_table[h]` = `byte_value + 1` (0 means "no entry stored").
    ///
    /// Updated at each `update` call: `match_table[hash(ctx3)] ← true_byte+1`
    /// (before advancing ctx3).  At prediction time `hash(ctx3)` is looked up
    /// to get the most-recently observed next-byte for thiscontext.
    match_table: Box<[u16]>,

    // ── Context-dependent mixer ───────────────────────────────────────────────

    /// Per-last-byte log-weight vectors.
    ///
    /// `log_alpha[c][k]` is the log-weight for sub-model `k` when the
    /// preceding byte was `c`.  All weights start at 0.0 (uniform mix).
    log_alpha: Box<[[f64; K]]>,

    /// The `ctx1` value that was active when `rebuild_cumul` last ran.
    ///
    /// Stored so `update_mixer` can modify the correct weight vector even
    /// after `advance_contexts` has shifted `ctx1` forward.
    mixer_ctx: u8,

    // ── Cached cumulative distribution ────────────────────────────────────────

    cumul: Vec<u32>,
}

impl FxCmixModel {
    /// Creates a model covering only the byte values flagged `true` in
    /// `active`, plus the EOF sentinel.
    ///
    /// Both encoder and decoder must receive the identical mask.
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

        let e1: Box<[SubEntry]> = (0..ALPHABET_SIZE)
            .map(|_| SubEntry::new_laplace(num_slots))
            .collect::<Vec<_>>()
            .into_boxed_slice();

        let log_alpha: Box<[[f64; K]]> = vec![[0.0f64; K]; ALPHABET_SIZE]
            .into_boxed_slice();

        let match_table: Box<[u16]> = vec![0u16; MATCH_TABLE_SIZE]
            .into_boxed_slice();

        let mut model = Self {
            num_slots,
            slot_to_byte,
            byte_to_slot,
            e0: SubEntry::new_laplace(num_slots),
            e1,
            e2: HashMap::new(),
            e3: HashMap::new(),
            e4: HashMap::new(),
            esp1: HashMap::new(),
            esp2: HashMap::new(),
            e3_count: 0,
            e4_count: 0,
            ctx1: 0,
            ctx2: 0,
            ctx3: 0,
            ctx4: 0,
            hist: [0u8; 8],
            hist_pos: 0,
            seen: 0,
            match_table,
            log_alpha,
            mixer_ctx: 0,
            cumul: vec![0u32; num_slots + 1],
        };
        model.rebuild_cumul();
        model
    }

    /// Creates a model covering all 256 byte values plus EOF.
    ///
    /// Intended for unit tests.
    pub fn new() -> Self {
        Self::new_with_active(&[true; ALPHABET_SIZE])
    }

    // ── Context helpers ───────────────────────────────────────────────────────

    /// Returns the sparse-2a context key: packed (byte[−1], byte[−3]).
    #[inline]
    fn sp1_key(&self) -> u16 {
        let b3 = self.hist[self.hist_pos.wrapping_sub(3) & 7];
        ((self.ctx1 as u16) << 8) | b3 as u16
    }

    /// Returns the sparse-2b context key: packed (byte[−1], byte[−5]).
    #[inline]
    fn sp2_key(&self) -> u16 {
        let b5 = self.hist[self.hist_pos.wrapping_sub(5) & 7];
        ((self.ctx1 as u16) << 8) | b5 as u16
    }

    /// Hashes `ctx3` (24-bit) to a match-table index.
    #[inline]
    fn match_hash(&self) -> usize {
        let h = self.ctx3.wrapping_mul(0x9E37_79B9);
        (h as usize) & (MATCH_TABLE_SIZE - 1)
    }

    /// Returns the slot predicted by the match model, or `None` if the table
    /// has no entry or the stored byte is not in the active alphabet.
    #[inline]
    fn match_prediction(&self) -> Option<usize> {
        if self.seen < 3 {
            return None;
        }
        let entry = self.match_table[self.match_hash()];
        if entry == 0 {
            return None;
        }
        let b = (entry - 1) as u8;
        let s = self.byte_to_slot[b as usize];
        if s == u16::MAX {
            None
        } else {
            Some(s as usize)
        }
    }

    // ── Mixing weights ────────────────────────────────────────────────────────

    /// Returns softmax-normalised weights for context `ctx`.
    ///
    /// Uses the log-sum-exp trick for numerical stability.
    #[inline]
    fn mixing_weights_for(&self, ctx: usize) -> [f64; K] {
        let la = &self.log_alpha[ctx];
        let max_la = la.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let mut alpha = [0f64; K];
        let mut sum = 0f64;
        for (k, &la_k) in la.iter().enumerate() {
            alpha[k] = (la_k - max_la).exp();
            sum += alpha[k];
        }
        let inv = 1.0 / sum;
        for a in alpha.iter_mut() {
            *a *= inv;
        }
        alpha
    }

    // ── Sub-model probability accessors ──────────────────────────────────────

    /// Returns `(counts, total)` for sub-model `k` at the current context.
    ///
    /// Returns `(&[], 0)` for lazy entries that have not been allocated yet;
    /// callers treat this as a uniform Laplace prior.
    #[inline]
    fn sub_entry(&self, k: usize) -> (&[u16], u32) {
        match k {
            0 => (&self.e0.counts, self.e0.total),
            1 => {
                let e = &self.e1[self.ctx1 as usize];
                (&e.counts, e.total)
            }
            2 => self
                .e2
                .get(&self.ctx2)
                .map(|e| (e.counts.as_slice(), e.total))
                .unwrap_or((&[], 0)),
            3 => self
                .e3
                .get(&self.ctx3)
                .map(|e| (e.counts.as_slice(), e.total))
                .unwrap_or((&[], 0)),
            4 => self
                .e4
                .get(&self.ctx4)
                .map(|e| (e.counts.as_slice(), e.total))
                .unwrap_or((&[], 0)),
            5 => self
                .esp1
                .get(&self.sp1_key())
                .map(|e| (e.counts.as_slice(), e.total))
                .unwrap_or((&[], 0)),
            6 => self
                .esp2
                .get(&self.sp2_key())
                .map(|e| (e.counts.as_slice(), e.total))
                .unwrap_or((&[], 0)),
            _ => unreachable!(),
        }
    }

    // ── Cumulative distribution ───────────────────────────────────────────────

    /// Rebuilds `self.cumul` from the blended sub-model probabilities.
    ///
    /// Caches `self.mixer_ctx = ctx1` so that the subsequent `update_mixer`
    /// call modifies the correct weight vector.
    fn rebuild_cumul(&mut self) {
        self.mixer_ctx = self.ctx1;
        let ns = self.num_slots;

        let alpha = self.mixing_weights_for(self.ctx1 as usize);

        let mut blend_arr = [0f64; NUM_SLOTS];
        let blend = &mut blend_arr[..ns];

        for k in 0..K {
            // Minimum `seen` required before sub-model k is considered.
            let min_seen = match k {
                0 => 0,
                1 => 1,
                2 => 2,
                3 => 3,
                4 => 4,
                5 => 3, // sparse-2a: needs byte[−3]
                6 => 5, // sparse-2b: needs byte[−5]
                7 => 3, // match: needs ctx3
                _ => unreachable!(),
            };
            if self.seen < min_seen {
                continue;
            }

            if k == 7 {
                // Match model: virtual entry with MATCH_BOOST on matched slot.
                let total_f = (ns as u32 + MATCH_BOOST) as f64;
                let base = alpha[k] / total_f;
                for b in blend.iter_mut() {
                    *b += base;
                }
                if let Some(ms) = self.match_prediction() {
                    blend[ms] += alpha[k] * MATCH_BOOST as f64 / total_f;
                }
                continue;
            }

            let (counts, total) = self.sub_entry(k);
            if total == 0 {
                let contrib = alpha[k] / ns as f64;
                for b in blend.iter_mut() {
                    *b += contrib;
                }
            } else {
                let inv = alpha[k] / total as f64;
                for s in 0..ns {
                    blend[s] += counts[s] as f64 * inv;
                }
            }
        }

        // Quantise to integers in [1, MAX_DENOM] summing to ≤ MAX_DENOM.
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
        self.cumul[0] = 0;
        for s in 0..ns {
            self.cumul[s + 1] = self.cumul[s] + iw[s];
        }
    }

    // ── Sub-model update ──────────────────────────────────────────────────────

    /// Records `slot` in every sub-model table.
    fn update_sub_models(&mut self, slot: usize) {
        self.e0.observe(slot);
        self.e1[self.ctx1 as usize].observe(slot);

        self.e2
            .entry(self.ctx2)
            .or_insert_with(|| SubEntry::new_laplace(self.num_slots))
            .observe(slot);

        if let Some(e) = self.e3.get_mut(&self.ctx3) {
            e.observe(slot);
        } else if self.e3_count < MAX_O3 {
            let ns = self.num_slots;
            let mut e = SubEntry::new_laplace(ns);
            e.observe(slot);
            self.e3.insert(self.ctx3, e);
            self.e3_count += 1;
        }

        if let Some(e) = self.e4.get_mut(&self.ctx4) {
            e.observe(slot);
        } else if self.e4_count < MAX_O4 {
            let ns = self.num_slots;
            let mut e = SubEntry::new_laplace(ns);
            e.observe(slot);
            self.e4.insert(self.ctx4, e);
            self.e4_count += 1;
        }

        if self.seen >= 3 {
            let k1 = self.sp1_key();
            self.esp1
                .entry(k1)
                .or_insert_with(|| SubEntry::new_laplace(self.num_slots))
                .observe(slot);
        }

        if self.seen >= 5 {
            let k2 = self.sp2_key();
            self.esp2
                .entry(k2)
                .or_insert_with(|| SubEntry::new_laplace(self.num_slots))
                .observe(slot);
        }
    }

    // ── Match table update ────────────────────────────────────────────────────

    /// Stores `b` as the "next byte after current ctx3" in the match table.
    ///
    /// Must be called **before** `advance_contexts` so that the hash is
    /// computed from the context that was active at prediction time.
    #[inline]
    fn update_match_table(&mut self, b: u8) {
        if self.seen >= 3 {
            let h = self.match_hash();
            self.match_table[h] = b as u16 + 1;
        }
    }

    // ── Mixer weight update ───────────────────────────────────────────────────

    /// Updates `log_alpha[mixer_ctx]` using the exponential weighting rule.
    ///
    /// The update is skipped (fx2-cmix optimisation) when the denominator
    /// contribution from the true slot already exceeds
    /// `(1 − SKIP_THRESHOLD) × denominator`.
    fn update_mixer(&mut self, slot: usize) {
        // Weight-update skipping: check how well the current prediction does.
        let denom = self.cumul[self.num_slots];
        if denom > 0 {
            let slot_weight = self.cumul[slot + 1] - self.cumul[slot];
            let frac = slot_weight as f64 / denom as f64;
            if frac >= 1.0 - SKIP_THRESHOLD {
                return;
            }
        }

        let ctx = self.mixer_ctx as usize;

        for k in 0..K {
            let min_seen = match k {
                0 => 0,
                1 => 1,
                2 => 2,
                3 => 3,
                4 => 4,
                5 => 3,
                6 => 5,
                7 => 3,
                _ => unreachable!(),
            };
            if self.seen < min_seen {
                continue;
            }

            let p_k = if k == 7 {
                match self.match_prediction() {
                    Some(ms) => {
                        let total = self.num_slots as f64 + MATCH_BOOST as f64;
                        if ms == slot {
                            (1.0 + MATCH_BOOST as f64) / total
                        } else {
                            1.0 / total
                        }
                    }
                    None => 1.0 / self.num_slots as f64,
                }
            } else {
                let (counts, total) = self.sub_entry(k);
                if total == 0 {
                    1.0 / self.num_slots as f64
                } else {
                    counts[slot] as f64 / total as f64
                }
            };

            self.log_alpha[ctx][k] += ETA * p_k.ln();
        }

        // Shift so the maximum log-weight is always 0 (prevents drift
        // and numerical underflow for consistently-poor sub-models).
        let max_la = self.log_alpha[ctx]
            .iter()
            .cloned()
            .fold(f64::NEG_INFINITY, f64::max);
        for la in self.log_alpha[ctx].iter_mut() {
            *la -= max_la;
        }
    }

    // ── Context advance ───────────────────────────────────────────────────────

    /// Advances all context registers and the history ring buffer with `b`.
    #[inline]
    fn advance_contexts(&mut self, b: u8) {
        self.hist[self.hist_pos & 7] = b;
        self.hist_pos = self.hist_pos.wrapping_add(1);

        self.ctx1 = b;
        self.ctx2 = (self.ctx2 << 8) | b as u16;
        self.ctx3 = ((self.ctx3 << 8) | b as u32) & 0x00FF_FFFF;
        self.ctx4 = self.ctx4.wrapping_mul(0x0104_3C47).wrapping_add(b as u32);
        self.seen = self.seen.saturating_add(1).min(8);
    }
}

// ── arithmetic_coding::Model implementation ───────────────────────────────────

impl Model for FxCmixModel {
    type B = u32;
    type Symbol = u8;
    type ValueError = std::convert::Infallible;

    fn probability(&self, symbol: Option<&u8>) -> Result<Range<u32>, Self::ValueError> {
        let slot = match symbol {
            Some(&b) => {
                let s = self.byte_to_slot[b as usize];
                if s == u16::MAX {
                    return Ok(0..0);
                }
                s as usize
            }
            None => self.num_slots - 1,
        };
        Ok(self.cumul[slot]..self.cumul[slot + 1])
    }

    fn symbol(&self, value: u32) -> Option<u8> {
        let ns = self.num_slots;
        let slot = self.cumul[..=ns]
            .partition_point(|&c| c <= value)
            .saturating_sub(1);
        if slot == ns - 1 {
            None
        } else {
            Some(self.slot_to_byte[slot])
        }
    }

    fn max_denominator(&self) -> u32 {
        MAX_DENOM
    }

    fn denominator(&self) -> u32 {
        self.cumul[self.num_slots]
    }

    fn update(&mut self, symbol: Option<&u8>) {
        let slot = match symbol {
            Some(&b) => {
                let s = self.byte_to_slot[b as usize];
                if s == u16::MAX {
                    return;
                }
                s as usize
            }
            None => self.num_slots - 1,
        };

        // Order matters: mixer reads pre-update counts; match table and
        // sub-models must be recorded before context is advanced.
        self.update_mixer(slot);
        if let Some(&b) = symbol {
            self.update_match_table(b);
        }
        self.update_sub_models(slot);
        if let Some(&b) = symbol {
            self.advance_contexts(b);
        }
        self.rebuild_cumul();
    }
}

// ── Unit tests ────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use arithmetic_coding::{Decoder, Encoder};
    use bitstream_io::{BigEndian, BitWrite, BitWriter, BitReader};
    use std::io::Cursor;

    fn roundtrip(data: &[u8]) {
        let active = {
            let mut m = [false; ALPHABET_SIZE];
            for &b in data {
                m[b as usize] = true;
            }
            m
        };

        let payload = {
            let model = FxCmixModel::new_with_active(&active);
            let mut bw = BitWriter::endian(Vec::new(), BigEndian);
            {
                let mut enc = Encoder::new(model, &mut bw);
                enc.encode_all(data.iter().copied())
                    .expect("encode_all failed");
            }
            bw.byte_align().expect("byte_align failed");
            bw.into_writer()
        };

        let out: Vec<u8> = {
            let model = FxCmixModel::new_with_active(&active);
            let br = BitReader::endian(Cursor::new(&payload), BigEndian);
            let mut dec = Decoder::new(model, br);
            dec.decode_all()
                .collect::<Result<Vec<u8>, _>>()
                .expect("decode_all failed")
        };

        assert_eq!(data, out.as_slice(), "roundtrip mismatch");
    }

    #[test]
    fn roundtrip_short() {
        roundtrip(b"hello world");
    }

    #[test]
    fn roundtrip_repeated() {
        roundtrip(&[b'a'; 512]);
    }

    #[test]
    fn roundtrip_all_bytes() {
        let data: Vec<u8> = (0u8..=255).collect();
        roundtrip(&data);
    }

    #[test]
    fn roundtrip_binary_pattern() {
        let data: Vec<u8> = (0..1024).map(|i| (i % 7) as u8).collect();
        roundtrip(&data);
    }

    #[test]
    fn probability_sums_to_denominator() {
        let model = FxCmixModel::new();
        let denom = model.denominator();
        assert!(
            denom <= MAX_DENOM,
            "denominator {denom} > MAX_DENOM {MAX_DENOM}"
        );
        let mut prev = 0u32;
        for b in 0u8..=255 {
            let Range { start, end } = model.probability(Some(&b)).unwrap();
            assert!(end > start, "zero-width slot for byte {b}");
            assert_eq!(start, prev);
            prev = end;
        }
        let Range { start, end } = model.probability(None).unwrap();
        assert!(end > start, "EOF slot is zero-width");
        assert_eq!(end, denom);
    }

    #[test]
    fn match_model_boosts_predicted_byte() {
        let mut model = FxCmixModel::new();
        // Warm up: feed "ABC" repeatedly so ctx3 = hash("ABC") is seen.
        for _ in 0..20 {
            model.update(Some(&b'A'));
            model.update(Some(&b'B'));
            model.update(Some(&b'C'));
        }
        // After many "ABC" sequences the match table should point to 'A'
        // as the next byte following context "CAB" (ctx3 was just set from
        // the last three bytes).  The prediction for 'A' should be
        // strictly better than uniform (1/257).
        let Range { start, end } = model.probability(Some(&b'A')).unwrap();
        let slot_weight = end - start;
        let denom = model.denominator();
        assert!(
            slot_weight * NUM_SLOTS as u32 > denom,
            "match model did not boost 'A': weight={slot_weight}, denom={denom}"
        );
    }

    #[test]
    fn context_weights_diverge_per_context() {
        let mut model = FxCmixModel::new();
        let initial: Vec<[f64; K]> = model.log_alpha.iter().copied().collect();

        for _ in 0..300 {
            model.update(Some(&b'X'));
            model.update(Some(&b'Y'));
        }

        let changed = model
            .log_alpha
            .iter()
            .zip(initial.iter())
            .any(|(a, b)| a != b);
        assert!(changed, "context-dependent weights never changed");
    }
}
