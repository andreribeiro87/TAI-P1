//! Mondrian Forest: Online Random Forest based on Mondrian Processes.
//!
//! This module implements an online random forest that can grow and split
//! tree nodes as new data arrives without requiring full retraining. It
//! uses the Mondrian process for tree construction and provides both
//! classification and concept drift detection capabilities.
//!
//! The key feature is that Mondrian Forests are truly incremental - each
//! new sample can be incorporated into the forest without rebuilding from
//! scratch, making them ideal for online compression scenarios.
//!
//! ## Output
//!
//! - Regime probability vector: `[p(text), p(binary), p(structured_binary), p(compressed)]`
//! - Drift signal: `(drift_detected: bool, error_ema: f32)`

mod classify;
mod forest;
mod forest_io;
mod io;
mod sampling;
mod tree;
mod types;

pub use classify::classify_regime;
pub use forest::MondrianForest;
pub use io::mondrian_weights_dir;
pub use tree::MondrianTree;
pub use types::RegimeType;

pub const REGIME_COUNT: usize = 4;
pub const FEATURE_DIM: usize = 41;
pub(crate) const MONDRIAN_BOOTSTRAP_MAGIC: &[u8; 4] = b"MNF1";
pub(crate) const MONDRIAN_BOOTSTRAP_VERSION: u32 = 1;
pub(crate) const DEFAULT_MONDRIAN_SEED: u64 = 0x4d4f_4e44_5249_414e;

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::*;

    fn unique_temp_path(name: &str) -> PathBuf {
        let suffix = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock before unix epoch")
            .as_nanos();
        std::env::temp_dir().join(format!("{name}_{suffix}.bin"))
    }

    #[test]
    fn test_regime_type_conversion() {
        assert_eq!(RegimeType::from_u8(0), RegimeType::Text);
        assert_eq!(RegimeType::from_u8(1), RegimeType::Binary);
        assert_eq!(RegimeType::from_u8(2), RegimeType::StructuredBinary);
        assert_eq!(RegimeType::from_u8(3), RegimeType::Compressed);
    }

    #[test]
    fn test_mondrian_tree_basic() {
        let mut tree = MondrianTree::new(4, 41);

        let features = [0.5f32; 41];
        tree.update(&features, 0);

        assert_eq!(tree.stats.n_samples, 1);
    }

    #[test]
    fn test_mondrian_tree_multiple_updates() {
        let mut tree = MondrianTree::new(4, 10);

        for i in 0..20 {
            let mut features = [0.0f32; 10];
            for j in 0..10 {
                features[j] = (i as f32 + j as f32 * 0.1) / 20.0;
            }
            tree.update(&features, i % 4);
        }

        assert!(tree.stats.n_samples > 0);
    }

    #[test]
    fn test_mondrian_tree_predict() {
        let mut tree = MondrianTree::new(4, 10);

        for i in 0..10 {
            let mut features = [0.0f32; 10];
            for j in 0..10 {
                features[j] = if i < 5 { 0.2 } else { 0.8 };
            }
            tree.update(&features, if i < 5 { 0 } else { 1 });
        }

        let test_features = [0.8f32; 10];
        let pred = tree.predict(&test_features);
        assert!(pred < 4);
    }

    #[test]
    fn test_mondrian_forest_basic() {
        let mut forest = MondrianForest::new(5);

        let features = [0.5f32; 41];
        let label = 0;
        forest.update(&features, label);

        assert_eq!(forest.total_samples, 1);
    }

    #[test]
    fn test_mondrian_forest_predict() {
        let mut forest = MondrianForest::new(5);

        for i in 0..30 {
            let mut features = [0.0f32; 41];
            for j in 0..41 {
                features[j] = (i as f32 + j as f32 * 0.1) / 30.0;
            }
            let label = i % 4;
            forest.update(&features, label);
        }

        let test_features = [0.7f32; 41];
        let probs = forest.predict_proba(&test_features);
        assert_eq!(probs.len(), 4);

        let sum: f32 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 0.01);
    }

    #[test]
    fn test_regime_vector() {
        let forest = MondrianForest::new(5);
        let features = [0.5f32; 41];
        let regime = forest.get_regime_vector(&features);
        assert_eq!(regime.len(), REGIME_COUNT);

        let sum: f32 = regime.iter().sum();
        assert!((sum - 1.0).abs() < 0.01);
    }

    #[test]
    fn test_drift_signal_initial() {
        let forest = MondrianForest::new(5);
        let (drift, _) = forest.get_drift_signal();
        assert!(!drift);
    }

    #[test]
    fn test_classify_regime() {
        assert_eq!(classify_regime(8.0, 0.1, 0.1, 0.95), RegimeType::Compressed);
        assert_eq!(classify_regime(3.0, 0.9, 0.2, 0.5), RegimeType::Text);
        assert_eq!(
            classify_regime(3.0, 0.1, 0.5, 0.3),
            RegimeType::StructuredBinary
        );
        assert_eq!(classify_regime(5.0, 0.5, 0.3, 0.6), RegimeType::Binary);
    }

    #[test]
    fn test_forest_reset() {
        let mut forest = MondrianForest::new(5);

        let features = [0.5f32; 41];
        forest.update(&features, 0);
        forest.update(&features, 1);

        assert!(forest.total_samples > 0);

        forest.reset();
        assert_eq!(forest.total_samples, 0);
        assert_eq!(forest.error_ema, 0.0);
    }

    #[test]
    fn test_predict_and_update_with_feature_builder() {
        use crate::model::feature_vec::FeatureVecBuilder;

        let mut forest = MondrianForest::new(5);
        let mut fb = FeatureVecBuilder::new();
        let mut history = Vec::new();

        for i in 0..10 {
            let byte = (i * 17) as u8;
            let feature = fb.build(&history, None, history.len(), 0, false, 0, 0);
            forest.update(&feature, i % 4);
            fb.update(byte);
            history.push(byte);
        }

        let probs = forest.predict_and_update(b'x');
        assert_eq!(probs.len(), REGIME_COUNT);

        let sum: f32 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 0.01);
    }

    #[test]
    fn test_load_mondrian_bootstrap() {
        let path = unique_temp_path("mondrian_bootstrap");

        let mut bytes = Vec::new();
        bytes.extend_from_slice(MONDRIAN_BOOTSTRAP_MAGIC);
        bytes.extend_from_slice(&MONDRIAN_BOOTSTRAP_VERSION.to_le_bytes());
        bytes.extend_from_slice(&(1u32).to_le_bytes());
        bytes.extend_from_slice(&(REGIME_COUNT as u32).to_le_bytes());
        bytes.extend_from_slice(&(FEATURE_DIM as u32).to_le_bytes());
        bytes.extend_from_slice(&10.0f32.to_le_bytes());
        bytes.extend_from_slice(&(20i32).to_le_bytes());
        bytes.extend_from_slice(&0.15f32.to_le_bytes());
        bytes.extend_from_slice(&0.01f32.to_le_bytes());
        bytes.extend_from_slice(&(100u32).to_le_bytes());
        bytes.extend_from_slice(&0.0f32.to_le_bytes());
        bytes.extend_from_slice(&(3u64).to_le_bytes());
        bytes.push(0);
        bytes.extend_from_slice(&(123u64).to_le_bytes());

        bytes.extend_from_slice(&(3i64).to_le_bytes());
        bytes.extend_from_slice(&(1i32).to_le_bytes());
        bytes.extend_from_slice(&(1u32).to_le_bytes());
        bytes.extend_from_slice(&(-1i32).to_le_bytes());
        bytes.extend_from_slice(&0.0f32.to_le_bytes());
        bytes.extend_from_slice(&(-1i32).to_le_bytes());
        bytes.extend_from_slice(&(-1i32).to_le_bytes());
        bytes.extend_from_slice(&(3i64).to_le_bytes());
        bytes.extend_from_slice(&(0i32).to_le_bytes());
        for _ in 0..FEATURE_DIM {
            bytes.extend_from_slice(&0.0f32.to_le_bytes());
        }
        for _ in 0..FEATURE_DIM {
            bytes.extend_from_slice(&1.0f32.to_le_bytes());
        }
        for count in [2i64, 1, 0, 0] {
            bytes.extend_from_slice(&count.to_le_bytes());
        }

        fs::write(&path, bytes).expect("failed to write Mondrian bootstrap fixture");

        let forest = MondrianForest::load_bootstrap(&path).expect("failed to load bootstrap");
        assert_eq!(forest.n_trees, 1);
        assert_eq!(forest.total_samples, 3);

        let probs = forest.predict_proba(&[0.5f32; FEATURE_DIM]);
        assert_eq!(probs.len(), REGIME_COUNT);

        let _ = fs::remove_file(path);
    }
}
