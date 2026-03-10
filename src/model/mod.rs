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
//! | [`LstmModel`]            | LSTM (H=16, Adam)  | Yes      | full sequence|
//! | [`CMixModel`]            | Context mixing     | Yes      | orders 0–4   |
//! | [`FxCmixModel`]          | FxCmix (fx2-cmix)  | Yes      | orders+sparse+match|
//! | [`BwtM03Model`]          | BWT + order-1      | Yes      | BWT block transform |
//! | [`FenwickOrder0Model`]   | Fenwick tree       | Yes      | None         |
//! | [`FenwickOrder1Model`]   | Fenwick tree       | Yes      | last 1 byte  |
//! | [`FenwickOrder2Model`]   | Fenwick tree       | Yes      | last 2 bytes |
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

pub mod bwt;
pub mod cm;
pub mod fenwick;
// pub mod lstm;
pub mod lstm2;
pub mod lz;
pub mod markov;
pub mod order0;
pub mod ppm;

use clap::ValueEnum;

use arithmetic_coding::Model;

use bwt::BwtM03Model;
use cm::{CMixModel, FxCmixModel};
use fenwick::{FenwickOrder0Model, FenwickOrder1Model, FenwickOrder2Model};
// use lstm::LstmModel;
use lstm2::LstmModel as Lstm2Model;
use lz::{Lz77Model, Lz78Model};
use markov::{Order1Model, Order2Model, Order3Model};
use order0::adaptive::AdaptiveOrder0Model;
use order0::r#static::Order0Model;
use ppm::{PpmModel, PpmStarModel, PpmdModel, PpmzModel};

/// Number of distinct symbol values in the alphabet.
///
/// For a full-byte alphabet this is 256 (values `0x00..=0xFF`).
/// Change this constant to work with a smaller alphabet
/// (e.g. `128` for 7-bit data, `4` for DNA bases).
pub const ALPHABET_SIZE: usize = 256;

/// Maximum number of coding slots: one per symbol value plus one EOF sentinel.
///
/// Equals `ALPHABET_SIZE + 1`.  Models that assign every symbol its own slot
/// (Order-0, Order-1, Fenwick, …) use this as the fixed table width.
pub const NUM_SLOTS: usize = ALPHABET_SIZE + 1;

/// Maximum allowed total frequency (denominator) shared by all models.
///
/// The `arithmetic-coding` crate's 32-bit range coder keeps its internal
/// range above `2^16`; this cap of `2^14 = 16 384` leaves comfortable
/// headroom for `NUM_SLOTS` probability slots while still fitting in a `u32`.
pub const MAX_DENOM: u32 = 1 << 14;

// ── Shared active-alphabet helpers ───────────────────────────────────────────

/// Derives a presence mask from raw input data.
///
/// Returns a `[bool; 256]` where `mask[b]` is `true` iff byte value `b`
/// appears at least once in `data`.  Used by all models that restrict their
/// coding alphabet to bytes actually present in the file.
pub fn active_mask_from_data(data: &[u8]) -> [bool; ALPHABET_SIZE] {
    let mut mask = [false; ALPHABET_SIZE];
    for &b in data {
        mask[b as usize] = true;
    }
    mask
}

/// Encodes an active-byte mask as a `[u32; ALPHABET_SIZE]` header table.
///
/// `freq[i] = 1` means byte `i` is active; `0` means it is absent.
/// This format is written to the compressed-file header so decompressors
/// can reconstruct an identical model alphabet.
pub fn mask_to_freq(mask: &[bool; ALPHABET_SIZE]) -> [u32; ALPHABET_SIZE] {
    let mut freq = [0u32; ALPHABET_SIZE];
    for (i, &active) in mask.iter().enumerate() {
        freq[i] = active as u32;
    }
    freq
}

/// Reconstructs an active-byte mask from a header frequency table.
///
/// The inverse of [`mask_to_freq`]: any non-zero entry is treated as active.
pub fn freq_to_mask(freq: &[u32; ALPHABET_SIZE]) -> [bool; ALPHABET_SIZE] {
    let mut mask = [false; ALPHABET_SIZE];
    for (i, &f) in freq.iter().enumerate() {
        mask[i] = f != 0;
    }
    mask
}

// ── CompressModel trait ───────────────────────────────────────────────────────

/// Construction and metadata trait for the compress / decompress pipeline.
///
/// Every concrete model usable with [`DynModel`] must implement this trait.
/// It supplies two factory methods and a flag that controls whether a
/// frequency table is written to the compressed-file header.
pub trait CompressModel:
    Model<B = u32, Symbol = u8, ValueError = std::convert::Infallible>
{
    /// `true` when the model stores an `ALPHABET_SIZE`×u32 frequency / alphabet table in the header.
    const HAS_FREQ_TABLE: bool;

    /// Build the model at compression time.
    ///
    /// Returns the model together with an optional frequency table
    /// (`Some` when [`HAS_FREQ_TABLE`](Self::HAS_FREQ_TABLE) is `true`).
    fn build_for_compress(data: &[u8]) -> (Self, Option<[u32; ALPHABET_SIZE]>)
    where
        Self: Sized;

    /// Reconstruct the model at decompression time from the header data.
    fn build_from_header(frequencies: Option<&[u32; ALPHABET_SIZE]>) -> Self
    where
        Self: Sized;
}

// ── CompressModel implementations ─────────────────────────────────────────────

impl CompressModel for Order0Model {
    const HAS_FREQ_TABLE: bool = true;

    fn build_for_compress(data: &[u8]) -> (Self, Option<[u32; ALPHABET_SIZE]>) {
        let freq = Self::build_frequencies(data);
        (Self::new_freq(&freq), Some(freq))
    }

    fn build_from_header(frequencies: Option<&[u32; ALPHABET_SIZE]>) -> Self {
        Self::new_freq(frequencies.expect("Order0 decompression requires a frequency table"))
    }
}

macro_rules! impl_adaptive_compress_model {
    ($($ty:ty),* $(,)?) => { $(
        impl CompressModel for $ty {
            const HAS_FREQ_TABLE: bool = false;

            fn build_for_compress(_data: &[u8]) -> (Self, Option<[u32; ALPHABET_SIZE]>) {
                (Self::new(), None)
            }

            fn build_from_header(_frequencies: Option<&[u32; ALPHABET_SIZE]>) -> Self {
                Self::new()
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
    BwtM03Model,
);

macro_rules! impl_ppm_compress_model {
    ($($ty:ty => $name:expr),* $(,)?) => { $(
        impl CompressModel for $ty {
            const HAS_FREQ_TABLE: bool = true;

            fn build_for_compress(data: &[u8]) -> (Self, Option<[u32; ALPHABET_SIZE]>) {
                let mask = active_mask_from_data(data);
                let freq = mask_to_freq(&mask);
                (Self::new_with_active(&mask), Some(freq))
            }

            fn build_from_header(frequencies: Option<&[u32; ALPHABET_SIZE]>) -> Self {
                let mask = freq_to_mask(
                    frequencies.expect(concat!($name, " decompression requires the alphabet table")),
                );
                Self::new_with_active(&mask)
            }
        }
    )* };
}

impl_ppm_compress_model!(
    PpmModel     => "PpmLite",
    PpmzModel    => "PpmZ",
    PpmdModel    => "PpmD",
    PpmStarModel => "PpmStar",
    Lz77Model    => "Lz77",
    Lz78Model    => "Lz78",
    Lstm2Model   => "Lstm2",
    CMixModel    => "CMix",
    FxCmixModel  => "FxCmix",
);

// impl CompressModel for LstmModel {
//     const HAS_FREQ_TABLE: bool = false;

//     fn build_for_compress(_data: &[u8]) -> (Self, Option<[u32; ALPHABET_SIZE]>) {
//         (Self::new(), None)
//     }

//     fn build_from_header(_frequencies: Option<&[u32; ALPHABET_SIZE]>) -> Self {
//         Self::new()
//     }
// }

// ── Single-source model registry ─────────────────────────────────────────────

/// Generates [`ModelKind`], [`DynModel`], and all associated boilerplate from
/// a single table.  To add a new model, append one entry here and implement
/// [`CompressModel`] on the concrete type above.
macro_rules! define_models {
    ($(
        $(#[$meta:meta])*
        $variant:ident = $disc:expr, $label:expr, $model_ty:ty;
    )*) => {
        /// Identifies which probability model was used to compress a file.
        ///
        /// Stored as a single byte in the compressed-file header so the
        /// decompressor can reconstruct the exact same model.
        #[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
        #[repr(u8)]
        pub enum ModelKind {
            $(
                $(#[$meta])*
                $variant = $disc,
            )*
        }

        impl ModelKind {
            /// All supported model kinds, in definition order.
            pub const ALL: &'static [ModelKind] = &[$(ModelKind::$variant),*];

            /// Human-readable label for display and logging.
            pub fn label(self) -> &'static str {
                match self {
                    $(ModelKind::$variant => $label,)*
                }
            }

            /// Whether this model stores a frequency / alphabet table in the header.
            pub fn has_freq_table(self) -> bool {
                match self {
                    $(ModelKind::$variant => <$model_ty as CompressModel>::HAS_FREQ_TABLE,)*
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

        /// Runtime-selected model that wraps every concrete variant.
        ///
        /// Uses enum dispatch (zero-cost) rather than trait objects.
        /// Construct via [`DynModel::for_compress`] or [`DynModel::from_header`].
        pub enum DynModel {
            $(
                $(#[$meta])*
                $variant($model_ty),
            )*
        }

        impl DynModel {
            /// Builds the model for compression.
            ///
            /// Returns the model and an optional frequency table
            /// (to be stored in the header).
            pub fn for_compress(kind: ModelKind, data: &[u8]) -> (Self, Option<[u32; ALPHABET_SIZE]>) {
                match kind {
                    $(ModelKind::$variant => {
                        let (m, f) = <$model_ty as CompressModel>::build_for_compress(data);
                        (DynModel::$variant(m), f)
                    })*
                }
            }

            /// Reconstructs the model for decompression from header data.
            ///
            /// # Panics
            ///
            /// Panics when `frequencies` is `None` for a model that requires it.
            pub fn from_header(kind: ModelKind, frequencies: Option<&[u32; ALPHABET_SIZE]>) -> Self {
                match kind {
                    $(ModelKind::$variant => {
                        DynModel::$variant(
                            <$model_ty as CompressModel>::build_from_header(frequencies),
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
                &self,
                symbol: Option<&u8>,
            ) -> Result<std::ops::Range<u32>, Self::ValueError> {
                match self { $(DynModel::$variant(m) => m.probability(symbol),)* }
            }

            fn symbol(&self, value: u32) -> Option<u8> {
                match self { $(DynModel::$variant(m) => m.symbol(value),)* }
            }

            fn max_denominator(&self) -> u32 {
                MAX_DENOM
            }

            fn denominator(&self) -> u32 {
                match self { $(DynModel::$variant(m) => m.denominator(),)* }
            }

            fn update(&mut self, symbol: Option<&u8>) {
                match self { $(DynModel::$variant(m) => m.update(symbol),)* }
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
    /// Online LSTM model: single-layer LSTM (H = 64) trained with Adam after
    /// every symbol; pure Rust, no ML library required.
    // Lstm = 14, "lstm (online LSTM H=16, Adam, grad-accum-8)", LstmModel;

    Lstm2 = 17, "lstm (online LSTM H=16, Adam, grad-accum-8)", Lstm2Model;
    /// Context-mixing model: blends five order-(0–4) adaptive sub-models via
    /// online exponential weighting (PAQ-style mixer).
    CMix = 15, "cmix (context mixing, orders 0-4, exp-weight mixer)", CMixModel;
    /// FxCmix: context-dependent mixer (256 weight vectors), 8 sub-models
    /// (orders 0–4 + sparse-2a + sparse-2b + match model), weight-update
    /// skipping.  Inspired by fx2-cmix by Kaido Orav & Byron Knoll.
    FxCmix = 16, "fxcmix (fx2-cmix: ctx-dep weights, sparse+match, update-skip)", FxCmixModel;
    /// BWT (Burrows-Wheeler Transform) + order-1 adaptive Markov back-end,
    /// inspired by the M03 context-aware block-sort compression algorithm
    /// by Michael A. Maniscalco and bsc-m03 by Ilya Grebnov.
    /// The BWT primary index (4 bytes LE) is stored in the compressed header's
    /// `extra_data` field; the statistical model resets for each block.
    BwtM03 = 18, "bwt-m03 (BWT + order-1 arithmetic coder, M03-inspired)", BwtM03Model;

    HeuristicFast = 19, "heuristic-fast (inferred from file type, fast)", Order0Model;
    HeuristicNormalFast = 20, "heuristic-normal-fast (inferred from file type, normal fast)", Order0Model;
    HeuristicNormalAccurate = 21, "heuristic-normal-accurate (inferred from file type, normal accurate)", Order0Model;
    HeuristicAccurate = 22, "heuristic-accurate (inferred from file type, accurate)", Order0Model;
}

// ── Extra-header extensions ───────────────────────────────────────────────────

impl ModelKind {
    /// Number of model-specific bytes appended to the header after the optional
    /// frequency table.  Zero for all models except block-transform ones.
    ///
    /// The bytes are written and read in the same fixed positions every time
    /// for a given model kind, so no length prefix is needed.
    pub fn extra_data_size(self) -> usize {
        match self {
            ModelKind::BwtM03 => 4, // u32 LE BWT primary index
            _ => 0,
        }
    }
}

// ── Block-transform hooks on DynModel ────────────────────────────────────────

impl DynModel {
    /// Optionally pre-processes `data` before arithmetic encoding.
    ///
    /// Returns `(transformed_data, extra_header_bytes)`.  For most models both
    /// the first value is `None` (caller uses original `data`) and the second
    /// is empty.  For [`ModelKind::BwtM03`] the first value is the
    /// BWT-transformed block and the second is the 4-byte primary index.
    pub fn preprocess(kind: ModelKind, data: &[u8]) -> (Option<Vec<u8>>, Vec<u8>) {
        match kind {
            ModelKind::BwtM03 => {
                let (transformed, extra) = BwtM03Model::preprocess(data);
                (Some(transformed), extra)
            }
            _ => (None, Vec::new()),
        }
    }

    /// Optionally post-processes decoded bytes after arithmetic decoding.
    ///
    /// For most models this is a no-op.  For [`ModelKind::BwtM03`] it applies
    /// the inverse BWT using the stored primary index from `extra`.
    pub fn postprocess(kind: ModelKind, data: Vec<u8>, extra: &[u8]) -> Vec<u8> {
        match kind {
            ModelKind::BwtM03 => BwtM03Model::postprocess(data, extra),
            _ => data,
        }
    }
}
