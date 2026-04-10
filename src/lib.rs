//! TAI-P1 – lossless compressor/decompressor library.
//!
//! ## Architecture
//!
//! The library is split into two tightly-coupled but strictly separated layers:
//!
//! | Layer    | Module                           | Responsibility                                     |
//! |----------|----------------------------------|----------------------------------------------------|
//! | Modeling | [`model`]                        | Build a probability distribution over byte symbols |
//! | Coding   | [`arithmetic-coding`] (external) | Encode/decode symbols from a probability range     |
//!
//! The [`compress`] and [`decompress`] modules wire these layers together and
//! add a compact binary [`header`] to the compressed stream.
//!
//! ## Quick start
//!
//! ```no_run
//! use tai_p1::{
//!     compress::compress,
//!     decompress::decompress,
//!     model::ModelKind,
//!     transformation::bwt::BwtM03Transformation,
//! };
//!
//! let original = b"hello, arithmetic coding!";
//! let bwt = BwtM03Transformation {};
//! let compressed = compress(original, ModelKind::Order1, &[&bwt]).unwrap();
//! let recovered  = decompress(&compressed).unwrap();
//! assert_eq!(recovered, original);
//! ```

pub mod benchmark;
pub mod bins;
pub mod compress;
pub mod decompress;
pub mod embedded_weights;
pub mod header;
pub mod heuristic;
pub mod image_frontend;
pub mod lcg;
pub mod meta;
pub mod mmap;
pub mod model;
pub mod prng;
pub mod transformation;
