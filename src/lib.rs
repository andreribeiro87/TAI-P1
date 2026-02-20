//! TAI-P1 – lossless compressor/decompressor library.
//!
//! ## Architecture
//!
//! The library is split into two tightly-coupled but strictly separated layers:
//!
//! | Layer   | Module                   | Responsibility                        |
//! |---------|--------------------------|---------------------------------------|
//! | Modeling | [`model`]               | Count symbol frequencies, build a static probability distribution |
//! | Coding  | [`arithmetic-coding`] (external) | Encode/decode symbols from a probability range |
//!
//! The [`compress`] and [`decompress`] modules wire these layers together and
//! add a compact binary [`header`] to the compressed stream.
//!
//! ## Quick start
//!
//! ```no_run
//! use tai_p1::{compress::compress, decompress::decompress};
//!
//! let original = b"hello, arithmetic coding!";
//! let compressed = compress(original).unwrap();
//! let recovered  = decompress(&compressed).unwrap();
//! assert_eq!(recovered, original);
//! ```

pub mod benchmark;
pub mod compress;
pub mod decompress;
pub mod header;
pub mod model;
