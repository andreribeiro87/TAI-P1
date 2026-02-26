//! Order-0 static model for arithmetic coding.
//!
//! A static order-0 model counts the raw byte frequencies of the entire input
//! once, applies Laplace smoothing (each symbol starts at 1), scales the
//! frequencies to fit within [`MAX_DENOM`], and then uses those fixed
//! probabilities throughout the entire encoding or decoding pass.
//!
//! Because the model never adapts, the encoder and decoder must share the same
//! frequency table – which is stored verbatim in the compressed file header.
//!
//! This crate uses the [`arithmetic-coding`] crate (credit: Jordan
//! <https://crates.io/crates/arithmetic-coding>) for the actual range-coding
//! arithmetic.

pub mod order0;
