//! Shared logic for the per-model binary targets.
//!
//! [`runner`] exposes [`runner::run_compress`] and [`runner::run_decompress`]
//! which are re-exported here for convenient access from each binary entry
//! point (e.g. `use tai_p1::bins::{run_compress, run_decompress}`).

pub mod runner;

pub use runner::{named_compress_main, named_decompress_main, run_compress, run_decompress};
