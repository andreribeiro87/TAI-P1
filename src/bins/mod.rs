//! Shared logic for the per-model binary targets.
//!
//! The [`generated`] module provides generic, monomorphic helper functions
//! for compress and decompress that avoid pulling in [`DynModel`] or the
//! heuristic / XGBoost code paths.  Each generated binary stub in `src/bin/`
//! inlines its own model-dispatch match with only the model types it needs,
//! so the linker (with LTO) strips everything else.

pub mod generated;

pub use generated::{named_model_compress_main, named_model_decompress_main};
