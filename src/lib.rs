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
pub mod mmap;
pub mod model;
pub mod prng;
pub mod transformation;

#[test]
fn indexed_models_round_trip() {
    use model::ModelKind::*;
    for kind in [
        Order0,
        Order1,
        Order0Adaptive,
        FenwickOrder0,
        FenwickOrder1,
        PpmLite,
        PpmZ,
        PpmD,
    ] {
        for n in [1, 4, 16, 64] {
            let input = b"the quick brown fox jumps over the lazy dog\n".repeat(n);
            let archive = compress::compress_silent(&input, kind, &[]).unwrap();
            assert_eq!(decompress::decompress_silent(&archive).unwrap(), input);
        }
    }
}
