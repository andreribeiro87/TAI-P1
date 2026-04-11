//! Probability models for arithmetic coding.
//!
//! This module provides a portfolio of models that can be plugged into the
//! [`arithmetic-coding`](https://crates.io/crates/arithmetic-coding) crate.
//! Each model implements [`arithmetic_coding::Model`] and can therefore be
//! passed directly to [`arithmetic_coding::Encoder`] and
//! [`arithmetic_coding::Decoder`].
//!
//! ## Available models
//!
//! | Model                    | Kind               | Adaptive | Context      |
//! |--------------------------|--------------------|---------:|--------------|
//! | [`Order0Model`]          | Static histogram   | No       | None         |
//! | [`AdaptiveOrder0Model`]  | Adaptive histogram | Yes      | None         |
//! | [`Order1Model`]          | Markov             | Yes      | last 1 byte  |
//! | [`Order2Model`]          | Markov             | Yes      | last 2 bytes |
//! | [`Order3Model`]          | Markov             | Yes      | last 3 bytes |
//! | [`PpmModel`]             | PPM blend          | Yes      | orders 0–3   |
//! | [`PpmzModel`]            | PPM C + SEE        | Yes      | orders 0–4   |
//! | [`PpmdModel`]            | PPM-D Method D     | Yes      | orders 0–8   |
//! | [`PpmStarModel`]         | PPM* deterministic | Yes      | orders 0–16  |
//! | [`Lz77Model`]            | LZ77 match coder   | Yes      | window 256 KB|
//! | [`Lz78Model`]            | LZ78 trie coder    | Yes      | phrase trie  |
//! | [`CMixModel`]            | Context mixing     | Yes      | orders 0–4   |
//! | [`FxCmixModel`]          | FxCmix (fx2-cmix)  | Yes      | orders+sparse+match|
//! | [`FenwickOrder0Model`]   | Fenwick tree       | Yes      | None         |
//! | [`FenwickOrder1Model`]   | Fenwick tree       | Yes      | last 1 byte  |
//! | [`FenwickOrder2Model`]   | Fenwick tree       | Yes      | last 2 bytes |
//! | [`DepletingModel`]       | Depleting histogram| Yes      | global freqs |
//! | [`LookaheadModel`]       | Adaptive+depleting | Yes      | global+local |
//!
//! Use [`DynModel`] to select a model at runtime (e.g. from a CLI argument)
//! while keeping the encoding pipeline monomorphic.
//!
//! ## Adding a new model
//!
//! 1. Create a new module with a struct that implements [`arithmetic_coding::Model`].
//! 2. Implement [`CompressModel`] on it.
//! 3. Add a single entry to the [`define_models!`] invocation at the bottom of this file.
//!
//! ## Credit
//!
//! The arithmetic-coding crate used for the range-coding stage is authored by
//! Jordan – <https://crates.io/crates/arithmetic-coding>.

pub mod cm;
pub mod feature_vec;
pub mod fenwick;
pub mod gated_mlp;
pub mod glibc_rand;
pub mod hyper;
pub mod lookahead;
pub mod lz;
pub mod markov;
pub mod mondrian_forest;
pub mod neural_apm;
pub mod order0;
pub mod ppm;
pub mod rwkv;
pub mod xgboost;

use std::collections::HashMap;

use arithmetic_coding::Model;

use cm::{CMixModel, FxCmixModel};
use fenwick::{FenwickOrder0Model, FenwickOrder1Model, FenwickOrder2Model};
use glibc_rand::GlibcRandByteModel;
use hyper::HyperMegaModel;
use lookahead::{DepletingModel, LookaheadModel};
use lz::{Lz77Model, Lz78Model};
use markov::{Order1Model, Order2Model, Order3Model};
use order0::adaptive::AdaptiveOrder0Model;
use order0::r#static::Order0Model;
use ppm::{PpmModel, PpmStarModel, PpmdModel, PpmzModel};

/// Number of distinct symbol values in the byte alphabet (0x00..=0xFF).
pub const ALPHABET_SIZE: usize = 256;

/// Maximum allowed total frequency (denominator) shared by all models.
pub const MAX_DENOM: u32 = 1 << 14;

// ── Dynamic alphabet ─────────────────────────────────────────────────────────

/// Derives a sorted alphabet (unique byte values) from raw input data.
pub fn alphabet_from_data(data: &[u8]) -> Vec<u8> {
    let mut seen = [false; ALPHABET_SIZE];
    for &b in data {
        seen[b as usize] = true;
    }
    (0u8..=255).filter(|&b| seen[b as usize]).collect()
}

/// Derives a `[bool; 256]` active mask from an alphabet slice.
pub fn mask_from_alphabet(alphabet: &[u8]) -> [bool; ALPHABET_SIZE] {
    let mut mask = [false; ALPHABET_SIZE];
    for &b in alphabet {
        mask[b as usize] = true;
    }
    mask
}

/// Decodes model-metadata frequency data written by the static Order0 model.
pub fn decode_model_freq(data: &[u8], n: usize) -> Vec<u32> {
    assert!(
        data.len() == n * 4,
        "model freq metadata: expected {} bytes, got {}",
        n * 4,
        data.len()
    );
    data.chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

// ── CompressModel trait ───────────────────────────────────────────────────────

/// Construction and metadata trait for the compress / decompress pipeline.
///
/// Every concrete model usable with [`DynModel`] must implement this trait.
/// It supplies two factory methods: one for compression and one for
/// decompression.  The alphabet is always stored in the compressed-file
/// header; `model_metadata` carries extra per-model data (e.g. the static
/// Order0 frequency table).
pub trait CompressModel:
    Model<B = u32, Symbol = u8, ValueError = std::convert::Infallible>
{
    /// Build the model at compression time.
    ///
    /// `alphabet` lists the unique byte values present in the data.
    /// Returns the model together with opaque model metadata to be stored
    /// in the compressed-file header (empty `Vec` when none is needed).
    fn build_for_compress(data: &[u8], alphabet: &[u8]) -> (Self, Vec<u8>)
    where
        Self: Sized;

    /// Reconstruct the model at decompression time from header data.
    fn build_from_header(
        alphabet: &[u8],
        additions: HashMap<u32, u8>,
        model_metadata: &[u8],
    ) -> Self
    where
        Self: Sized;
}

// ── CompressModel implementations ─────────────────────────────────────────────

impl CompressModel for Order0Model {
    fn build_for_compress(data: &[u8], alphabet: &[u8]) -> (Self, Vec<u8>) {
        let freq = Self::build_frequencies(data, alphabet);
        let meta: Vec<u8> = freq.iter().flat_map(|f| f.to_le_bytes()).collect();
        (Self::new_with_alphabet_and_freq(alphabet, &freq), meta)
    }

    fn build_from_header(
        alphabet: &[u8],
        _additions: HashMap<u32, u8>,
        model_metadata: &[u8],
    ) -> Self {
        let freq = decode_model_freq(model_metadata, alphabet.len());
        Self::new_with_alphabet_and_freq(alphabet, &freq)
    }
}

macro_rules! impl_adaptive_compress_model {
    ($($ty:ty),* $(,)?) => { $(
        impl CompressModel for $ty {
            fn build_for_compress(_data: &[u8], alphabet: &[u8]) -> (Self, Vec<u8>) {
                (Self::new_with_alphabet(alphabet), Vec::new())
            }

            fn build_from_header(alphabet: &[u8], _additions: HashMap<u32, u8>, _model_metadata: &[u8]) -> Self {
                Self::new_with_alphabet(alphabet)
            }
        }
    )* };
}

impl_adaptive_compress_model!(
    AdaptiveOrder0Model,
    Order1Model,
    Order2Model,
    Order3Model,
    FenwickOrder0Model,
    FenwickOrder1Model,
    FenwickOrder2Model,
    GlibcRandByteModel
);

macro_rules! impl_alphabet_compress_model {
    ($($ty:ty),* $(,)?) => { $(
        impl CompressModel for $ty {
            fn build_for_compress(_data: &[u8], alphabet: &[u8]) -> (Self, Vec<u8>) {
                (Self::new_with_alphabet(alphabet), Vec::new())
            }

            fn build_from_header(alphabet: &[u8], _additions: HashMap<u32, u8>, _model_metadata: &[u8]) -> Self {
                Self::new_with_alphabet(alphabet)
            }
        }
    )* };
}

impl_alphabet_compress_model!(
    PpmModel,
    PpmzModel,
    PpmdModel,
    PpmStarModel,
    Lz77Model,
    Lz78Model,
    CMixModel,
    FxCmixModel,
    HyperMegaModel,
);

// ── Single-source model registry ─────────────────────────────────────────────

/// Generates [`ModelKind`], [`DynModel`], and all associated boilerplate from
/// a single table.  To add a new model, append one entry here and implement
/// [`CompressModel`] on the concrete type above.
macro_rules! define_models {
    ($(
        $(#[$meta:meta])*
        $variant:ident = $disc:expr, $label:expr, $model_ty:ty;
    )*) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        #[repr(u8)]
        pub enum ModelKind {
            $(
                $(#[$meta])*
                $variant = $disc,
            )*
        }

        impl ModelKind {
            pub const ALL: &'static [ModelKind] = &[$(ModelKind::$variant),*];

            pub fn label(self) -> &'static str {
                match self {
                    $(ModelKind::$variant => $label,)*
                }
            }
        }

        impl TryFrom<u8> for ModelKind {
            type Error = std::io::Error;

            fn try_from(v: u8) -> Result<Self, Self::Error> {
                match v {
                    $($disc => Ok(ModelKind::$variant),)*
                    _ => Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        format!("unknown model kind byte {v:#04x}"),
                    )),
                }
            }
        }

        pub enum DynModel {
            $(
                $(#[$meta])*
                $variant($model_ty),
            )*
        }

        impl DynModel {
            pub fn for_compress(kind: ModelKind, data: &[u8], alphabet: &[u8]) -> (Self, Vec<u8>) {
                match kind {
                    $(ModelKind::$variant => {
                        let (m, meta) = <$model_ty as CompressModel>::build_for_compress(data, alphabet);
                        (DynModel::$variant(m), meta)
                    })*
                }
            }

            pub fn from_header(
                kind: ModelKind,
                alphabet: &[u8],
                additions: HashMap<u32, u8>,
                model_metadata: &[u8],
            ) -> Self {
                match kind {
                    $(ModelKind::$variant => {
                        DynModel::$variant(
                            <$model_ty as CompressModel>::build_from_header(alphabet, additions, model_metadata),
                        )
                    })*
                }
            }
        }

        impl Model for DynModel {
            type B = u32;
            type Symbol = u8;
            type ValueError = std::convert::Infallible;

            fn probability(
                &mut self,
                symbol: Option<&u8>,
                index: u32,
            ) -> Result<std::ops::Range<u32>, Self::ValueError> {
                match self { $(DynModel::$variant(m) => m.probability(symbol, index),)* }
            }

            fn symbol(&mut self, value: u32, index: u32) -> Option<u8> {
                match self { $(DynModel::$variant(m) => m.symbol(value, index),)* }
            }

            fn max_denominator(&mut self) -> u32 {
                MAX_DENOM
            }

            fn denominator(&mut self) -> u32 {
                match self { $(DynModel::$variant(m) => m.denominator(),)* }
            }

            fn update(&mut self, symbol: Option<&u8>, index: u32) {
                match self { $(DynModel::$variant(m) => m.update(symbol, index),)* }
            }

            fn alphabet(&mut self) -> Vec<u8> {
                match self { $(DynModel::$variant(m) => m.alphabet(),)* }
            }

            fn add_symbol_to_alphabet(&mut self, symbol: u8, index: u32) {
                match self { $(DynModel::$variant(m) => m.add_symbol_to_alphabet(symbol, index),)* }
            }

            fn alphabet_additions(&mut self) -> HashMap<u32, u8> {
                match self { $(DynModel::$variant(m) => m.alphabet_additions(),)* }
            }
        }
    };
}

define_models! {
    /// Static order-0 histogram model. Frequency table is stored in the header.
    Order0 = 0, "order-0 (static histogram)", Order0Model;
    /// Adaptive first-order Markov model (bigram context, ≈ 130 KB RAM).
    Order1 = 1, "order-1 (adaptive Markov)", Order1Model;
    /// Adaptive second-order Markov model (trigram context, ≈ 33 MB RAM).
    Order2 = 2, "order-2 (adaptive Markov)", Order2Model;
    /// Adaptive third-order Markov model (4-gram context, ≤ 1 GB RAM, lazy).
    Order3 = 3, "order-3 (adaptive Markov, lazy)", Order3Model;
    /// Adaptive order-0 model with a uniform prior. No header data required.
    Order0Adaptive = 4, "order-0 (adaptive with uniform prior)", AdaptiveOrder0Model;
    /// PPM-lite model with blended context orders 0–4 (≤ 1 GB RAM, lazy).
    PpmLite = 5, "ppm-lite (blended orders 0-4)", PpmModel;
    /// PPMZ: PPM C with full exclusion and Secondary Escape Estimation (≤ 1 GB RAM, lazy).
    PpmZ = 6, "ppmz (PPM C with SEE)", PpmzModel;
    /// Adaptive order-0 model using a Fenwick tree for O(log n) updates.
    FenwickOrder0 = 7, "fenwick-order-0 (adaptive Fenwick tree, no context)", FenwickOrder0Model;
    /// Adaptive order-1 model using per-context Fenwick trees (≈ 512 KiB RAM).
    FenwickOrder1 = 8, "fenwick-order-1 (adaptive Fenwick tree, 1-byte context)", FenwickOrder1Model;
    /// Adaptive order-2 model using lazy per-context Fenwick trees (≤ 128 MiB RAM).
    FenwickOrder2 = 9, "fenwick-order-2 (adaptive Fenwick tree, 2-byte context, lazy)", FenwickOrder2Model;
    /// PPM-D: full exclusion with Shkarin's Method D escape, context orders 0–8.
    PpmD = 10, "ppm-d (Shkarin Method D escape, orders 0-8)", PpmdModel;
    /// PPM*: deterministic-context shortcut + Method D escape, context orders 0–16.
    PpmStar = 11, "ppm-star (deterministic shortcut + Method D, orders 0-16)", PpmStarModel;
    /// LZ77-inspired model: sliding-window hash-chain match finder drives a
    /// three-level Method D probability blend (match-byte × prev-byte context).
    Lz77 = 12, "lz77 (sliding-window match-byte context, 256 KB window)", Lz77Model;
    /// LZ78 trie model: phrase trie conditions the probability distribution;
    /// current trie node blended with global root fallback via Method D.
    Lz78 = 13, "lz78 (phrase-trie context, up to 500K nodes)", Lz78Model;
    /// Depleting model: tracks remaining byte counts from a global histogram.
    /// Symbols whose count reaches zero are excluded, giving them 0-bit cost.
    Depleting = 14, "depleting (global look-ahead, freq depletion)", DepletingModel;
    /// Context-mixing model: blends five order-(0–4) adaptive sub-models via
    /// online exponential weighting (PAQ-style mixer).
    CMix = 15, "cmix (context mixing, orders 0-4, exp-weight mixer)", CMixModel;
    /// FxCmix: context-dependent mixer (256 weight vectors), 8 sub-models
    /// (orders 0–4 + sparse-2a + sparse-2b + match model), weight-update
    /// skipping.  Inspired by fx2-cmix by Kaido Orav & Byron Knoll.
    FxCmix = 16, "fxcmix (fx2-cmix: ctx-dep weights, sparse+match, update-skip)", FxCmixModel;
    /// Look-ahead model: blends depleting global histogram with an adaptive
    /// order-0 model via a configurable step ratio for local adaptivity.
    Lookahead = 17, "lookahead (adaptive + depleting blend, step_ratio=0.5)", LookaheadModel;
    /// Specialized predictor for glibc-style lagged pseudo-random byte streams.
    GlibcRandByte = 18, "glibc-rand-byte (lagged 31/3 two-candidate predictor)", GlibcRandByteModel;

    HeuristicFast = 19, "heuristic-fast (inferred from file type, fast)", Order0Model;
    HeuristicNormalFast = 20, "heuristic-normal-fast (inferred from file type, normal fast)", Order0Model;
    HeuristicNormalAccurate = 21, "heuristic-normal-accurate (inferred from file type, normal accurate)", Order0Model;
    HeuristicAccurate = 22, "heuristic-accurate (inferred from file type, accurate)", Order0Model;
    /// Heavyweight geometric ensemble over FxCmix, PPM, Fenwick, and LZ experts.
    HyperMega = 23, "hyper-mega (geometric ensemble over fxcmix + ppm + fenwick + lz77)", HyperMegaModel;
}

impl ModelKind {
    pub fn prefers_identity_transform(self) -> bool {
        matches!(self, ModelKind::GlibcRandByte)
    }
}
