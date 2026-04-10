//! FxCmix probability model for arithmetic coding.
//!
//! An extended context-mixing model inspired by the **fx2-cmix** Hutter Prize
//! submission by Kaido Orav and Byron Knoll
//! (<https://github.com/kaitz/fx2-cmix>, improvements incorporated into
//! cmix v21).
//!
//! ## Key improvements over [`CMixModel`](super::super::cmix::CMixModel)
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

use std::collections::HashMap;

use crate::model::mondrian_forest::MondrianForest;

use super::super::{
    ALPHABET_SIZE, MAX_O3, MAX_O4, SubEntry, build_alphabet, normalize_log_weights, softmax_into,
};

/// Number of sub-models in the mixture.
pub(super) const K: usize = 8;

/// Learning rate η for the per-context exponential weighting update.
pub(super) const ETA: f64 = 0.04;

/// Prediction confidence threshold for weight-update skipping.
pub(super) const SKIP_THRESHOLD: f64 = 1e-4;

/// Learning-rate multiplier applied immediately after Mondrian drift detection.
pub(super) const DRIFT_ETA_MULTIPLIER: f64 = 5.0;

/// Number of updates that keep the boosted learning rate active after drift.
pub(super) const DRIFT_BOOST_STEPS: usize = 1024;

/// Fallback Mondrian size when no bootstrap artifact is present on disk.
const MONDRIAN_FALLBACK_TREES: usize = 5;

/// Number of entries in the match model's hash table.  64 K × 2 B = 128 KB.
pub(super) const MATCH_TABLE_SIZE: usize = 1 << 16;

/// Extra probability mass given to the byte predicted by the match model.
///
/// The virtual match-model SubEntry has count = 1 for every slot and
/// `count += MATCH_BOOST` for the matched slot, with
/// `total = num_slots + MATCH_BOOST`.
pub(super) const MATCH_BOOST: u32 = 16;

pub(super) fn load_fxcmix_mondrian() -> MondrianForest {
    MondrianForest::load_default().unwrap_or_else(|_| MondrianForest::new(MONDRIAN_FALLBACK_TREES))
}

/// Extended context-mixing model with context-dependent weights, sparse
/// contexts, a match model, and weight-update skipping.
///
/// Construct with [`FxCmixModel::new_with_alphabet`] for both compression and
/// decompression.  Both sides must receive the same alphabet so that
/// their internal states stay identical.
pub struct FxCmixModel {
    pub(super) num_slots: usize,
    pub(super) slot_to_byte: Vec<u8>,
    pub(super) byte_to_slot: [u16; ALPHABET_SIZE],

    pub(super) e0: SubEntry,
    pub(super) e1: Box<[SubEntry]>,
    pub(super) e2: HashMap<u16, SubEntry>,
    pub(super) e3: HashMap<u32, SubEntry>,
    pub(super) e4: HashMap<u32, SubEntry>,
    pub(super) esp1: HashMap<u16, SubEntry>,
    pub(super) esp2: HashMap<u16, SubEntry>,

    pub(super) e3_count: usize,
    pub(super) e4_count: usize,

    pub(super) ctx1: u8,
    pub(super) ctx2: u16,
    pub(super) ctx3: u32,
    pub(super) ctx4: u32,

    /// Circular buffer of the 8 most-recently seen bytes.
    pub(super) hist: [u8; 8],
    pub(super) hist_pos: usize,

    /// Number of symbols seen so far, saturated at 8.
    pub(super) seen: usize,

    /// `match_table[h]` = `byte_value + 1` (0 means "no entry stored").
    pub(super) match_table: Box<[u16]>,

    /// Per-last-byte log-weight vectors.  `log_alpha[c][k]` is the log-weight
    /// for sub-model `k` when the preceding byte was `c`.
    pub(super) log_alpha: Box<[[f64; K]]>,

    /// The `ctx1` value that was active when `rebuild_cumul` last ran.
    pub(super) mixer_ctx: u8,

    /// Mondrian forest that tracks regime shifts from the same byte stream.
    pub(super) mondrian: MondrianForest,

    /// Remaining updates that should use the drift-boosted mixer learning rate.
    pub(super) drift_boost_remaining: usize,

    pub(super) cumul: Vec<u32>,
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

    /// Creates a model covering all 256 byte values. Intended for unit tests.
    pub fn new() -> Self {
        let alphabet: Vec<u8> = (0u8..=255).collect();
        Self::new_with_alphabet(&alphabet)
    }
}

impl Default for FxCmixModel {
    fn default() -> Self {
        Self::new()
    }
}

pub(super) fn mixing_weights_for(log_alpha_row: &[f64; K]) -> [f64; K] {
    let mut alpha = [0f64; K];
    softmax_into(log_alpha_row, &mut alpha);
    alpha
}

pub(super) fn normalize_row(log_alpha_row: &mut [f64; K]) {
    normalize_log_weights(log_alpha_row);
}
