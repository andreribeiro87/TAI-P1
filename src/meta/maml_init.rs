//! Weight loading utilities for pre-trained models.
//!
//! Provides centralized functions for loading flat `f32` binary arrays
//! exported from the Python training pipeline.  All weights are stored
//! as little-endian `f32` values.
//!
//! ## Usage
//!
//! ```rust
//! use tai_p1::meta::maml_init;
//!
//! let weights = maml_init::load_f32("weights/bin/mamba3_embedding_weight.bin");
//! assert_eq!(weights.len(), 256 * 128);
//! ```

/// Load a flat `f32` array from a little-endian binary file.
///
/// Panics if the file does not exist or has an invalid length (not a multiple of 4).
pub fn load_f32(path: &str) -> Vec<f32> {
    let bytes =
        std::fs::read(path).unwrap_or_else(|e| panic!("Failed to read weight file {path}: {e}"));
    assert!(
        bytes.len() % 4 == 0,
        "Weight file {path} has invalid length {} (not a multiple of 4)",
        bytes.len()
    );
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Load a flat `f32` array, returning `None` if the file doesn't exist.
pub fn try_load_f32(path: &str) -> Option<Vec<f32>> {
    if !std::path::Path::new(path).exists() {
        return None;
    }
    Some(load_f32(path))
}

/// Load a flat `f32` array from a subdirectory with a prefix.
///
/// Equivalent to `load_f32(&format!("{dir}/{prefix}.bin"))`.
pub fn load_f32_prefixed(dir: &str, prefix: &str) -> Vec<f32> {
    load_f32(&format!("{dir}/{prefix}.bin"))
}

/// Check whether a weight file exists.
pub fn weight_file_exists(dir: &str, prefix: &str) -> bool {
    std::path::Path::new(&format!("{dir}/{prefix}.bin")).exists()
}

/// Get the default weights directory.
///
/// Checks `WEIGHTS_DIR` environment variable first, falls back to `weights/bin`.
pub fn default_weights_dir() -> String {
    std::env::var("WEIGHTS_DIR").unwrap_or_else(|_| "weights/bin".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_load_reorder_weights() {
        let dir = default_weights_dir();
        if !weight_file_exists(&dir, "reorder_layer1_weight") {
            return;
        }
        let w = load_f32_prefixed(&dir, "reorder_layer1_weight");
        assert_eq!(w.len(), 64 * 32);
    }

    #[test]
    fn test_load_mamba3_embedding() {
        let dir = default_weights_dir();
        if !weight_file_exists(&dir, "mamba3_embedding_weight") {
            return;
        }
        let w = load_f32_prefixed(&dir, "mamba3_embedding_weight");
        assert_eq!(w.len(), 256 * 128);
    }
}
