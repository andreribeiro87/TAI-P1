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
//! | Model                 | Kind               | Adaptive | Context     |
//! |-----------------------|--------------------|----------|-------------|
//! | [`Order0Model`]       | Static histogram   | No       | None        |
//! | [`Order1Model`]       | Markov             | Yes      | last 1 byte |
//! | [`Order2Model`]       | Markov             | Yes      | last 2 bytes|
//! | [`Order3Model`]       | Markov             | Yes      | last 3 bytes|
//!
//! Use [`DynModel`] to select a model at runtime (e.g. from a CLI argument)
//! while keeping the encoding pipeline monomorphic.
//!
//! ## Credit
//!
//! The arithmetic-coding crate used for the range-coding stage is authored by
//! Jordan – <https://crates.io/crates/arithmetic-coding>.

pub mod markov;

pub mod order0;

pub mod ppm;

pub mod ppmz;

use clap::ValueEnum;
use markov::{Order1Model, Order2Model, Order3Model};

use order0::r#static::Order0Model;

use order0::adaptive::AdaptiveOrder0Model;

use ppm::{PpmModel, active_mask_from_data, freq_to_mask, mask_to_freq};

use ppmz::PpmzModel;

use arithmetic_coding::Model;

/// Maximum allowed total frequency (denominator) shared by all models.
///
/// The `arithmetic-coding` crate's 32-bit range coder keeps its internal
/// range above `2^16`; this cap of `2^14 = 16 384` leaves comfortable
/// headroom for 257 probability slots while still fitting in a `u32`.
pub const MAX_DENOM: u32 = 1 << 14;

// ── Model selector ────────────────────────────────────────────────────────────

/// Identifies which probability model was used to compress a file.
///
/// This value is stored as a single byte in the compressed-file header so the
/// decompressor can reconstruct the exact same model without any additional
/// configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
#[repr(u8)]
pub enum ModelKind {
    /// Static order-0 histogram model. Frequency table is stored in the header.
    Order0 = 0,
    /// Adaptive order-0 model with a uniform prior. No header data required.
    Order0Adaptive = 4,
    /// Adaptive first-order Markov model (bigram context, ≈ 130 KB RAM).
    Order1 = 1,
    /// Adaptive second-order Markov model (trigram context, ≈ 33 MB RAM).
    Order2 = 2,
    /// Adaptive third-order Markov model (4-gram context, ≤ 1 GB RAM, lazy).
    Order3 = 3,
    /// PPM-lite model with blended context orders 0–4 (≤ 1 GB RAM, lazy).
    PpmLite = 5,
    /// PPMZ: PPM C with full exclusion and Secondary Escape Estimation (≤ 1 GB RAM, lazy).
    PpmZ = 6,
}

impl ModelKind {
    const LABELS: [&'static str; 7] = [
        "order-0 (static histogram)",            // 0
        "order-1 (adaptive Markov)",             // 1
        "order-2 (adaptive Markov)",             // 2
        "order-3 (adaptive Markov, lazy)",       // 3
        "order-0 (adaptive with uniform prior)", // 4
        "ppm-lite (blended orders 0-4)",         // 5
        "ppmz (PPM C with SEE)",                 // 6
    ];

    pub fn label(self) -> &'static str {
        Self::LABELS[self as usize]
    }
}

impl TryFrom<u8> for ModelKind {
    type Error = std::io::Error;

    fn try_from(v: u8) -> Result<Self, Self::Error> {
        match v {
            0 => Ok(Self::Order0),
            1 => Ok(Self::Order1),
            2 => Ok(Self::Order2),
            3 => Ok(Self::Order3),
            4 => Ok(Self::Order0Adaptive),
            5 => Ok(Self::PpmLite),
            6 => Ok(Self::PpmZ),
            _ => Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("unknown model kind byte {v:#04x}"),
            )),
        }
    }
}

// ── Runtime-dispatched model wrapper ─────────────────────────────────────────

/// A runtime-selected model that covers all supported model kinds.
///
/// `DynModel` wraps each concrete model variant and implements
/// [`arithmetic_coding::Model`], forwarding all method calls to the active
/// inner model.  Using an enum rather than trait objects keeps dispatch
/// zero-cost (monomorphic) while still permitting model selection at runtime.
///
/// Construct the right variant with [`DynModel::for_compress`] (compression)
/// or [`DynModel::from_header`] (decompression).
pub enum DynModel {
    /// Static order-0 model (two-pass, frequency table stored in header).
    Order0(Order0Model),
    /// Adaptive order-1 Markov model.
    Order1(Order1Model),
    /// Adaptive order-2 Markov model.
    Order2(Order2Model),
    /// Adaptive order-3 Markov model (lazy HashMap).
    Order3(Order3Model),
    /// Adaptive order-0 model with uniform prior.
    Order0Adaptive(AdaptiveOrder0Model),
    /// PPM-lite model with blended context orders 0–4.
    PpmLite(PpmModel),
    /// PPMZ model: PPM C with full exclusion and SEE.
    PpmZ(PpmzModel),
}

impl DynModel {
    /// Builds the model for compression.
    ///
    /// Returns the constructed model together with an optional frequency table.
    /// For [`ModelKind::Order0`] the table is `Some(freq)` — it must be
    /// written to the compressed-file header.  For adaptive models it is
    /// `None` (no header data required).
    pub fn for_compress(kind: ModelKind, data: &[u8]) -> (Self, Option<[u32; 256]>) {
        match kind {
            ModelKind::Order0 => {
                let freq = Order0Model::build_frequencies(data);
                (DynModel::Order0(Order0Model::new_freq(&freq)), Some(freq))
            }
            ModelKind::Order0Adaptive => {
                (DynModel::Order0Adaptive(AdaptiveOrder0Model::new()), None)
            }
            ModelKind::Order1 => (DynModel::Order1(Order1Model::new()), None),
            ModelKind::Order2 => (DynModel::Order2(Order2Model::new()), None),
            ModelKind::Order3 => (DynModel::Order3(Order3Model::new()), None),
            ModelKind::PpmLite => {
                let mask = active_mask_from_data(data);
                let freq = mask_to_freq(&mask);
                (
                    DynModel::PpmLite(PpmModel::new_with_active(&mask)),
                    Some(freq),
                )
            }
            ModelKind::PpmZ => {
                let mask = active_mask_from_data(data);
                let freq = mask_to_freq(&mask);
                (
                    DynModel::PpmZ(PpmzModel::new_with_active(&mask)),
                    Some(freq),
                )
            }
        }
    }

    /// Reconstructs the model for decompression from the compressed-file header.
    ///
    /// For [`ModelKind::Order0`] the header's frequency table is required;
    /// for adaptive models the model is constructed from scratch (identical
    /// initial state as during compression).
    ///
    /// # Panics
    ///
    /// Panics if `kind` is `Order0` but `frequencies` is `None`.
    pub fn from_header(kind: ModelKind, frequencies: Option<&[u32; 256]>) -> Self {
        match kind {
            ModelKind::Order0 => DynModel::Order0(Order0Model::new_freq(
                frequencies.expect("Order0 decompression requires a frequency table"),
            )),
            ModelKind::Order1 => DynModel::Order1(Order1Model::new()),
            ModelKind::Order2 => DynModel::Order2(Order2Model::new()),
            ModelKind::Order3 => DynModel::Order3(Order3Model::new()),
            ModelKind::Order0Adaptive => DynModel::Order0Adaptive(AdaptiveOrder0Model::new()),
            ModelKind::PpmLite => {
                let mask = freq_to_mask(
                    frequencies.expect("PpmLite decompression requires the alphabet table"),
                );
                DynModel::PpmLite(PpmModel::new_with_active(&mask))
            }
            ModelKind::PpmZ => {
                let mask = freq_to_mask(
                    frequencies.expect("PpmZ decompression requires the alphabet table"),
                );
                DynModel::PpmZ(PpmzModel::new_with_active(&mask))
            }
        }
    }
}

macro_rules! dyn_model_dispatch {
    ($self:expr, |$m:ident| $body:expr) => {
        match $self {
            DynModel::Order0($m) => $body,
            DynModel::Order1($m) => $body,
            DynModel::Order2($m) => $body,
            DynModel::Order3($m) => $body,
            DynModel::Order0Adaptive($m) => $body,
            DynModel::PpmLite($m) => $body,
            DynModel::PpmZ($m) => $body,
        }
    };
}

impl Model for DynModel {
    type B = u32;
    type Symbol = u8;
    type ValueError = std::convert::Infallible;

    fn probability(&self, symbol: Option<&u8>) -> Result<std::ops::Range<u32>, Self::ValueError> {
        dyn_model_dispatch!(self, |m| m.probability(symbol))
    }

    fn symbol(&self, value: u32) -> Option<u8> {
        dyn_model_dispatch!(self, |m| m.symbol(value))
    }

    fn max_denominator(&self) -> u32 {
        MAX_DENOM
    }

    fn denominator(&self) -> u32 {
        dyn_model_dispatch!(self, |m| m.denominator())
    }

    fn update(&mut self, symbol: Option<&u8>) {
        dyn_model_dispatch!(self, |m| m.update(symbol))
    }
}
