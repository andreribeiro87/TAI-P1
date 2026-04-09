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

use crate::model::mondrian_forest::MondrianForest;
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
/// Learning-rate multiplier applied immediately after Mondrian drift detection.
const DRIFT_ETA_MULTIPLIER: f64 = 5.0;
/// Number of updates that keep the boosted learning rate active after drift.
const DRIFT_BOOST_STEPS: usize = 1024;
/// Fallback Mondrian size when no bootstrap artifact is present on disk.
const MONDRIAN_FALLBACK_TREES: usize = 5;

fn load_fxcmix_mondrian() -> MondrianForest {
    MondrianForest::load_default().unwrap_or_else(|_| MondrianForest::new(MONDRIAN_FALLBACK_TREES))
}

// ── FxCmix model ──────────────────────────────────────────────────────────────

/// Number of entries in the match model's hash table.  64 K × 2 B = 128 KB.
const MATCH_TABLE_SIZE: usize = 1 << 16;

/// Extra probability mass given to the byte predicted by the match model.
///
/// The virtual match-model SubEntry has count = 1 for every slot and
/// `count += MATCH_BOOST` for the matched slot, with
/// `total = num_slots + MATCH_BOOST`.
const MATCH_BOOST: u32 = 16;

/// Extended context-mixing model with context-dependent weights, sparse
/// contexts, a match model, and weight-update skipping.
///
/// Construct with [`FxCmixModel::new_with_active`] for both compression and
/// decompression.  Both sides must receive the same active-byte mask so that
/// their internal states stay identical.
use super::{
    ALPHABET_SIZE, MAX_DENOM, MAX_O3, MAX_O4, SubEntry, blend_f64_to_cumul,
    build_alphabet, normalize_log_weights, softmax_into,
};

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
    /// Mondrian forest that tracks regime shifts from the same byte stream.
    mondrian: MondrianForest,
    /// Remaining updates that should use the drift-boosted mixer learning rate.
    drift_boost_remaining: usize,

    // ── Cached cumulative distribution ────────────────────────────────────────
    cumul: Vec<u32>,
}

impl FxCmixModel {
    /// Creates a model covering only the byte values listed in `alphabet`.
    ///
    /// Both encoder and decoder must receive the identical alphabet.
    pub fn new_with_alphabet(alphabet: &[u8]) -> Self {
        let (byte_to_slot, slot_to_byte, num_slots) = build_alphabet(alphabet);

        let e1: Box<[SubEntry]> = (0..ALPHABET_SIZE)
            .map(|_| SubEntry::new_laplace(num_slots))
            .collect::<Vec<_>>()
            .into_boxed_slice();

        let log_alpha: Box<[[f64; K]]> = vec![[0.0f64; K]; ALPHABET_SIZE].into_boxed_slice();

        let match_table: Box<[u16]> = vec![0u16; MATCH_TABLE_SIZE].into_boxed_slice();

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
            mondrian: load_fxcmix_mondrian(),
            drift_boost_remaining: 0,
            cumul: vec![0u32; num_slots + 1],
        };
        model.rebuild_cumul();
        model
    }

    /// Creates a model covering all 256 byte values.
    ///
    /// Intended for unit tests.
    pub fn new() -> Self {
        let alphabet: Vec<u8> = (0u8..=255).collect();
        Self::new_with_alphabet(&alphabet)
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
        let mut alpha = [0f64; K];
        softmax_into(&self.log_alpha[ctx], &mut alpha);
        alpha
    }

    #[inline]
    fn mixer_eta(&self) -> f64 {
        if self.drift_boost_remaining > 0 {
            ETA * DRIFT_ETA_MULTIPLIER
        } else {
            ETA
        }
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

        let mut blend_arr = [0f64; ALPHABET_SIZE];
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

        blend_f64_to_cumul(blend, &mut self.cumul);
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
        let eta = self.mixer_eta();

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

            self.log_alpha[ctx][k] += eta * p_k.ln();
        }

        normalize_log_weights(&mut self.log_alpha[ctx]);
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

    fn probability(&mut self, symbol: Option<&u8>, _index: u32) -> Result<Range<u32>, Self::ValueError> {
        let slot = symbol
            .map(|&b| {
                let s = self.byte_to_slot[b as usize];
                if s == u16::MAX {
                    panic!("inactive byte in FxCmixModel::probability");
                }
                s as usize
            })
            .expect("EOF not supported");
        Ok(self.cumul[slot]..self.cumul[slot + 1])
    }

    fn symbol(&mut self, value: u32, _index: u32) -> Option<u8> {
        let ns = self.num_slots;
        let slot = self.cumul[..=ns]
            .partition_point(|&c| c <= value)
            .saturating_sub(1);
        Some(self.slot_to_byte[slot])
    }

    fn max_denominator(&mut self) -> u32 {
        MAX_DENOM
    }

    fn denominator(&mut self) -> u32 {
        self.cumul[self.num_slots]
    }

    fn update(&mut self, symbol: Option<&u8>, _index: u32) {
        let slot = symbol
            .map(|&b| {
                let s = self.byte_to_slot[b as usize];
                if s == u16::MAX {
                    panic!("inactive byte in FxCmixModel::update");
                }
                s as usize
            })
            .expect("EOF not supported");

        // Order matters: mixer reads pre-update counts; match table and
        // sub-models must be recorded before context is advanced.
        self.update_mixer(slot);
        if let Some(&b) = symbol {
            self.update_match_table(b);
        }
        self.update_sub_models(slot);
        if let Some(&b) = symbol {
            self.advance_contexts(b);
            let _ = self.mondrian.predict_and_update(b);
            let (drift_detected, _) = self.mondrian.get_drift_signal();
            if drift_detected {
                self.drift_boost_remaining = DRIFT_BOOST_STEPS;
                self.mondrian.reset_drift_signal();
            } else if self.drift_boost_remaining > 0 {
                self.drift_boost_remaining -= 1;
            }
        }
        self.rebuild_cumul();
    }

    fn alphabet(&mut self) -> Vec<u8> {
        self.slot_to_byte.clone()
    }

    fn add_symbol_to_alphabet(&mut self, _symbol: u8, _index: u32) {}

    fn alphabet_additions(&mut self) -> std::collections::HashMap<u32, u8> {
        std::collections::HashMap::new()
    }
}
