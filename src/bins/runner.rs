//! Shared entry-point logic for the per-model binary targets.
//!
//! Each model-specific binary (e.g. `compress_order1`, `decompress_order0`)
//! delegates to [`run_compress`] or [`run_decompress`] from this module.
//! Both functions mirror the corresponding `Command` branches in `main.rs`,
//! keeping every binary thin and the behaviour consistent.

use std::{fs, path::PathBuf, time::Instant};

use crate::{compress::compress, decompress::decompress, model::ModelKind};

/// Reads `input`, compresses it with the given `model`, and writes the result
/// to `output`.
///
/// Prints a one-line summary (sizes, compression ratio, elapsed time) to
/// stdout on success. Exits the process with status 1 on any error.
pub fn run_compress(model: ModelKind, input: PathBuf, output: PathBuf) {
    let data = fs::read(&input).unwrap_or_else(|e| {
        eprintln!("error: cannot read {}: {e}", input.display());
        std::process::exit(1);
    });

    println!("model: {}", model.label());

    let t0 = Instant::now();
    let compressed = compress(&data, model).unwrap_or_else(|e| {
        eprintln!("error: compression failed: {e}");
        std::process::exit(1);
    });
    let elapsed = t0.elapsed();

    fs::write(&output, &compressed).unwrap_or_else(|e| {
        eprintln!("error: cannot write {}: {e}", output.display());
        std::process::exit(1);
    });

    let ratio = if compressed.is_empty() {
        0.0
    } else {
        data.len() as f64 / compressed.len() as f64
    };
    println!(
        "compressed  {} → {}  ({:.3} MB → {:.3} MB, ratio {ratio:.3}, {elapsed:.3?})",
        input.display(),
        output.display(),
        data.len() as f64 / 1_048_576.0,
        compressed.len() as f64 / 1_048_576.0,
    );
}

/// Reads `input`, decompresses it (model is embedded in the file header), and
/// writes the result to `output`.
///
/// Prints a one-line summary (size, elapsed time) to stdout on success.
/// Exits the process with status 1 on any error.
pub fn run_decompress(input: PathBuf, output: PathBuf) {
    let data = fs::read(&input).unwrap_or_else(|e| {
        eprintln!("error: cannot read {}: {e}", input.display());
        std::process::exit(1);
    });

    let t0 = Instant::now();
    let decompressed = decompress(&data).unwrap_or_else(|e| {
        eprintln!("error: decompression failed: {e}");
        std::process::exit(1);
    });
    let elapsed = t0.elapsed();

    fs::write(&output, &decompressed).unwrap_or_else(|e| {
        eprintln!("error: cannot write {}: {e}", output.display());
        std::process::exit(1);
    });

    println!(
        "decompressed {} → {}  ({:.3} MB, {elapsed:.3?})",
        input.display(),
        output.display(),
        decompressed.len() as f64 / 1_048_576.0,
    );
}
